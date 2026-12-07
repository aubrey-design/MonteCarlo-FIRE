
from time import perf_counter

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from models.data_loader import load_data
from models.wealth import annual_cashflow
from models.monte_carlo import (
    generate_returns,
    simulate_wealth
)


# ==========================================
# 1. Page configuration
# ==========================================

st.set_page_config(
    page_title="我的財務自由模擬器",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}
[data-testid="stMetric"] {
    background-color: rgba(100, 130, 140, 0.08);
    padding: 18px;
    border-radius: 8px;
}
h1 {
    color: #25575D;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. Load existing dataset
# ==========================================

dataset, tax_rates, base_params = load_data()

CITY_NAMES = {
    "Taipei": "台北",
    "Hong Kong": "香港",
    "Singapore": "新加坡",
    "London": "倫敦"
}


def money(value):
    return f"{value:,.0f}"


# ==========================================
# 3. User interface
# ==========================================

st.title("我的財務自由模擬器")

st.caption(
    "MonteCarlo FIRE ｜ "
    "蒙地卡羅模擬 × 不確定性建模 × 向量化運算"
)

st.markdown(
    "如果我維持目前的薪資與生活方式，"
    "十年後有多少機會達到財務自由？"
)

with st.sidebar:

    st.header("個人財務條件")

    city = st.selectbox(
        "工作城市",
        ["Taipei", "Hong Kong", "Singapore", "London"],
        format_func=lambda x: CITY_NAMES[x]
    )

    country = dataset.loc[
        dataset["city"] == city
    ].iloc[0].copy()

    currency = country["currency"]
    exchange_rate = country["exchange_rate"]

    start_age = st.slider(
        "目前年齡",
        18, 60, 25
    )

    target_age = st.slider(
        "目標退休年齡",
        start_age + 1,
        80,
        max(start_age + 1, 35)
    )

    years = target_age - start_age

    monthly_salary = st.number_input(
        f"每月稅前薪資 ({currency})",
        min_value=0,
        value=60000 if city == "Taipei" else
        int(80000 * exchange_rate / 12),
        step=1000,
        key=f"salary_{city}"
    )

    monthly_expense = st.number_input(
        f"每月生活費 ({currency})",
        min_value=0,
        value=30000 if city == "Taipei" else
        int(country["monthly_cost_local"]),
        step=1000,
        key=f"expense_{city}"
    )

    initial_wealth = st.number_input(
        f"目前投資資產 ({currency})",
        min_value=0,
        value=0,
        step=10000,
        key=f"wealth_{city}"
    )

    part_time_income = st.number_input(
        f"退休後每月兼職淨收入 ({currency})",
        min_value=0,
        value=15000 if city == "Taipei" else
        int(12000 * exchange_rate / 12),
        step=1000,
        key=f"part_time_{city}"
    )

    st.divider()

    with st.expander("進階模型參數"):

        salary_growth = st.slider(
            "薪資年成長率 (%)",
            0.0, 15.0, 5.0, 0.5
        )

        expected_return = st.slider(
            "預期年化投資報酬率 (%)",
            0.0, 15.0, 7.0, 0.5
        )

        volatility = st.slider(
            "年化投資波動率 (%)",
            0.0, 40.0, 15.0, 1.0
        )

        inflation = st.slider(
            "年通膨率 (%)",
            0.0, 10.0, 2.5, 0.5
        )

        withdrawal_rate = st.slider(
            "假設資產提領率 (%)",
            2.0, 5.0, 4.0, 0.1
        )

        simulation_runs = st.selectbox(
            "蒙地卡羅模擬次數",
            [1000, 10000, 50000, 100000],
            index=1
        )

        random_seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=4294967295,
            value=42,
            step=1
        )


# ==========================================
# 4. Adapt user inputs to existing model
# ==========================================

params = base_params.copy()

params.update({
    "start_age": start_age,
    "target_age": target_age,

    # Existing model uses GBP internally
    "initial_salary":
        monthly_salary * 12 / exchange_rate,

    "initial_wealth":
        initial_wealth / exchange_rate,

    "salary_growth": salary_growth / 100,

    "expected_return": expected_return / 100,

    "return_volatility": volatility / 100,

    "inflation": inflation / 100,

    "withdrawal_rate": withdrawal_rate / 100,

    "part_time_income":
        part_time_income * 12 / exchange_rate,

    "simulation_runs": simulation_runs,

    "random_seed": random_seed
})

country["monthly_cost_gbp"] = (
    monthly_expense / exchange_rate
)

country["monthly_cost_local"] = monthly_expense

country["initial_salary_local"] = (
    monthly_salary * 12
)


# ==========================================
# 5. Cash flow and simulation engine
# ==========================================

start_time = perf_counter()

cashflows = np.array([
    annual_cashflow(
        country, tax_rates, params, year
    )["savings"]

    for year in range(years)
])

returns = generate_returns(params)

# Reuse existing simulation engine.
# Negative wealth is outside its original scope.
try:

    paths = simulate_wealth(
        country,
        tax_rates,
        params,
        returns
    )

    ruined = np.zeros(
        simulation_runs,
        dtype=bool
    )

except ValueError as error:

    if "Negative wealth" not in str(error):
        raise

    # Insolvent paths are treated as failures.
    # No borrowing or recovery after insolvency.
    paths = np.zeros(
        (simulation_runs, years + 1)
    )

    paths[:, 0] = params["initial_wealth"]

    ruined = np.zeros(
        simulation_runs,
        dtype=bool
    )

    for year in range(years):

        next_wealth = (
            paths[:, year]
            * (1 + returns[:, year])
            + cashflows[year]
        )

        ruined |= next_wealth < 0

        paths[:, year + 1] = np.where(
            ruined,
            0.0,
            next_wealth
        )

# Convert output back to local currency
paths = paths * exchange_rate

final_wealth = paths[:, -1]

elapsed_ms = (
    perf_counter() - start_time
) * 1000

p5, p50, p95 = np.percentile(
    final_wealth,
    [5, 50, 95]
)

mean_wealth = final_wealth.mean()

future_monthly_expense = (
    monthly_expense
    * (1 + inflation / 100) ** years
)

# Full FIRE threshold
full_target = (
    future_monthly_expense * 12
    / (withdrawal_rate / 100)
)

# Barista FIRE threshold
semi_target = (
    max(
        0,
        future_monthly_expense
        - part_time_income
    )
    * 12
    / (withdrawal_rate / 100)
)

full_probability = float(
    np.mean(
        (~ruined)
        & (final_wealth >= full_target)
    )
)

semi_probability = float(
    np.mean(
        (~ruined)
        & (final_wealth >= semi_target)
    )
)


# ==========================================
# 6. Main dashboard
# ==========================================

st.subheader(
    f"{CITY_NAMES[city]}｜"
    f"{start_age} 歲至 {target_age} 歲"
    "資產累積模擬"
)

st.caption(
    f"模擬期間 {years} 年 ｜ "
    f"{simulation_runs:,} 條隨機路徑 ｜ "
    f"計算耗時 {elapsed_ms:.2f} ms ｜ "
    f"幣別 {currency}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "P5｜較低資產情境",
    money(p5)
)

col2.metric(
    "P50｜資產中位數",
    money(p50)
)

col3.metric(
    "P95｜較高資產情境",
    money(p95)
)

st.divider()


# ==========================================
# 7. FIRE probability
# ==========================================

st.subheader("財務自由資產達標機率")

left, right = st.columns(2)

with left:

    st.markdown("### 完全退休 Full FIRE")

    st.metric(
        "資產達標機率",
        f"{full_probability:.2%}"
    )

    st.progress(full_probability)

    st.write(
        f"目標資產：{currency} "
        f"{money(full_target)}"
    )

    st.write(
        f"中位數資產缺口：{currency} "
        f"{money(max(0, full_target - p50))}"
    )

with right:

    st.markdown("### 半退休 Barista FIRE")

    st.metric(
        "資產達標機率",
        f"{semi_probability:.2%}"
    )

    st.progress(semi_probability)

    st.write(
        f"目標資產：{currency} "
        f"{money(semi_target)}"
    )

    st.write(
        f"中位數資產缺口：{currency} "
        f"{money(max(0, semi_target - p50))}"
    )

st.info(
    f"考慮通膨後，{target_age} 歲時"
    f"每月生活費約為 {currency} "
    f"{money(future_monthly_expense)}。"
)

if ruined.any():

    st.warning(
        f"共有 {ruined.mean():.2%} 的模擬路徑"
        "在累積期間出現資金不足，"
        "已列為未達標。"
    )


# ==========================================
# 8. Interactive wealth projection chart
# ==========================================

st.subheader("未來資產分布與不確定性")

ages = np.arange(
    start_age,
    target_age + 1
)

lower, median, upper = np.percentile(
    paths,
    [5, 50, 95],
    axis=0
)

# Deterministic baseline
baseline = np.zeros(years + 1)
baseline[0] = initial_wealth

baseline_ruined = False

for year in range(years):

    next_value = (
        baseline[year]
        * (1 + expected_return / 100)
        + cashflows[year] * exchange_rate
    )

    baseline_ruined |= next_value < 0

    baseline[year + 1] = (
        0 if baseline_ruined
        else next_value
    )

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=ages,
    y=upper,
    mode="lines",
    line=dict(width=0),
    showlegend=False,
    hoverinfo="skip"
))

fig.add_trace(go.Scatter(
    x=ages,
    y=lower,
    mode="lines",
    line=dict(width=0),
    fill="tonexty",
    fillcolor="rgba(37, 87, 93, 0.18)",
    name="P5–P95 資產區間"
))

fig.add_trace(go.Scatter(
    x=ages,
    y=median,
    mode="lines+markers",
    line=dict(
        color="#25575D",
        width=3
    ),
    name="Monte Carlo 中位數"
))

fig.add_trace(go.Scatter(
    x=ages,
    y=baseline,
    mode="lines",
    line=dict(
        color="#D97706",
        width=2,
        dash="dash"
    ),
    name="確定性基準模型"
))

fig.add_trace(go.Scatter(
    x=[target_age, target_age],
    y=[full_target, semi_target],
    mode="markers",
    marker=dict(
        color=["#9C4444", "#2563EB"],
        size=12,
        symbol="diamond"
    ),
    text=["完全退休門檻", "半退休門檻"],
    hovertemplate="%{text}: %{y:,.0f}<extra></extra>",
    name="目標年齡資產門檻"
))

fig.update_layout(
    height=420,
    xaxis_title="年齡",
    yaxis_title=f"累積資產 ({currency})",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        y=1.12
    ),
    margin=dict(
        l=20, r=20, t=40, b=20
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ==========================================
# 9. Terminal wealth distribution
# ==========================================

st.subheader("目標年齡的資產機率分布")

histogram = go.Figure()

histogram.add_trace(go.Histogram(
    x=final_wealth,
    nbinsx=60,
    marker_color="#397F87",
    opacity=0.8,
    name="模擬結果"
))

histogram.add_vline(
    x=full_target,
    line_color="#9C4444",
    line_dash="dash",
    annotation_text="完全退休門檻"
)

histogram.add_vline(
    x=semi_target,
    line_color="#2563EB",
    line_dash="dash",
    annotation_text="半退休門檻",
    annotation_position="bottom right"
)

histogram.update_layout(
    height=350,
    xaxis_title=f"最終資產 ({currency})",
    yaxis_title="模擬路徑數",
    bargap=0.03
)

st.plotly_chart(
    histogram,
    use_container_width=True
)


# ==========================================
# 10. Annual cash flow
# ==========================================

with st.expander("查看逐年現金流與資產明細"):

    records = []

    for year in range(years):

        flow = annual_cashflow(
            country, tax_rates, params, year
        )

        records.append({
            "年度": year + 1,
            "年齡": start_age + year + 1,
            "年薪":
                flow["salary"] * exchange_rate,
            "所得稅":
                flow["tax"] * exchange_rate,
            "生活費":
                flow["living_cost"] * exchange_rate,
            "年度結餘":
                flow["savings"] * exchange_rate,
            "資產中位數": median[year + 1]
        })

    table = pd.DataFrame(records)

    st.dataframe(
        table.round(0),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "下載模擬結果 CSV",
        data=table.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="personal_fire_simulation.csv",
        mime="text/csv"
    )


# ==========================================
# 11. Research methods
# ==========================================

with st.expander("研究方法與運算模型"):

    st.markdown("""
    - Deterministic Baseline：確定性基準模型
    - Monte Carlo Simulation：隨機模擬
    - Log-normal Distribution：對數常態成長因子
    - NumPy Vectorization：向量化運算
    - Fixed Random Seed：可重現的模擬結果
    """)

    st.latex(
        r"W_{t+1}=W_t(1+R_t)+F_t"
    )

    st.markdown("""
    本專案另設有獨立的 CRN、收斂性分析
    及向量化效能比較實驗。
    """)


st.divider()

st.caption(
    "研究用途聲明：本工具採用簡化的 2025 年所得稅、"
    "固定匯率及假設性投資報酬分布。"
    "未納入完整社會保險、退休金、失業及退休後"
    "長期資產消耗。達標機率並非實際退休成功率。"
    "本工具僅供計算模擬與學術研究使用。"
)
