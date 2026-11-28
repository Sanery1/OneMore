"""本地身体指标算术；不进行人群分类或诊断。"""
import math


class CalculationInputError(ValueError):
    """输入不适用导致的计算失败，不代表服务故障。"""


def number(value, name, *, positive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} 必须{'大于' if positive else '不小于'} 0")
    return value


def result(value, unit, method, *, estimate=False, **details):
    if not math.isfinite(value):
        raise ValueError("计算结果超出可表示范围")
    return {"value": round(value, 2), "unit": unit, "method": method,
            "is_estimate": estimate, **details}


def bmi_value(height_cm, weight_kg):
    height = number(height_cm, "height_cm") / 100
    weight = number(weight_kg, "weight_kg")
    if height * height == 0:
        raise ValueError("身高过小，无法计算")
    return weight / (height * height)


def calculate_bmi(height_cm, weight_kg):
    return result(bmi_value(height_cm, weight_kg), "kg/m²", "bmi")


def estimate_body_fat(height_cm, weight_kg, age_years, sex):
    """Deurenberg 1991，PMID 2043597；本产品仅开放 18–83 岁。

    原研究覆盖 7–83 岁、BMI 13.9–40.9，≤15 岁使用另一儿童公式。
    这里采用更窄的成人产品范围，不能据此声称所有成人均已验证。
    """
    age = number(age_years, "age_years")
    if not 18 <= age <= 83:
        raise ValueError("本体脂估算仅支持 18–83 岁，不使用儿童公式或外推年龄")
    if sex not in {"male", "female"}:
        raise ValueError("sex 必须为公式定义的 male 或 female，不能推测")
    bmi = bmi_value(height_cm, weight_kg)
    if not 13.9 <= bmi <= 40.9:
        raise ValueError("BMI 超出原研究样本 13.9–40.9 的范围，不进行外推")
    value = 1.20 * bmi + 0.23 * age - 10.8 * (sex == "male") - 5.4
    if not 0 < value < 100:
        raise ValueError("公式结果不在有效体脂百分比范围内，不进行截断")
    return result(value, "%", "deurenberg_1991_adult", estimate=True,
                  source_url="https://pubmed.ncbi.nlm.nih.gov/2043597/",
                  limitations="统计估算而非测量；原研究估计标准误约4.1个百分点，不是个人误差保证；肥胖者可能偏高，不能确认个体或特定人群适用性。")


def calculate_waist_height_ratio(waist_cm, height_cm):
    return result(number(waist_cm, "waist_cm") / number(height_cm, "height_cm"),
                  "ratio", "waist_height_ratio")


def calculate_waist_hip_ratio(waist_cm, hip_cm):
    return result(number(waist_cm, "waist_cm") / number(hip_cm, "hip_cm"),
                  "ratio", "waist_hip_ratio")
