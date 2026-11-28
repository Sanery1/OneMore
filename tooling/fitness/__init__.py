"""固定本地计算工具表。导入本模块不会初始化模型、存储或网络客户端。"""
from .body_metrics import (CalculationInputError, calculate_bmi, estimate_body_fat,
                           calculate_waist_height_ratio, calculate_waist_hip_ratio)
from .training import calculate_training_volume, calculate_pace
from .nutrition import convert_nutrition_label, calculate_macro_energy


def _schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _positive():
    return {"type": "number", "exclusiveMinimum": 0}


def _nonnegative():
    return {"type": "number", "minimum": 0}


# 每个工具仅有一份参数 Schema，供管理器与 Agent 包装复用。
TOOL_DEFINITIONS = {
    "calculate_bmi": ("general", "按明确给出的身高cm、体重kg计算BMI数值，不进行健康分类。", calculate_bmi,
                      _schema({"height_cm": _positive(), "weight_kg": _positive()})),
    "estimate_body_fat": ("general", "按Deurenberg 1991成人公式估算体脂率，需要明确年龄和公式性别变量；仅18–83岁，不是测量。", estimate_body_fat,
                          _schema({"height_cm": _positive(), "weight_kg": _positive(),
                                   "age_years": _positive(),
                                   "sex": {"type": "string", "enum": ["male", "female"]}})),
    "calculate_waist_height_ratio": ("general", "用明确提供的腰围cm和身高cm计算腰高比。", calculate_waist_height_ratio,
                                     _schema({"waist_cm": _positive(), "height_cm": _positive()})),
    "calculate_waist_hip_ratio": ("general", "用明确提供的腰围cm和臀围cm计算腰臀比。", calculate_waist_hip_ratio,
                                  _schema({"waist_cm": _positive(), "hip_cm": _positive()})),
    "calculate_training_volume": ("training", "统计每组明确外部负重kg乘次数的合计训练量，不估计自重有效负荷。", calculate_training_volume,
                                   _schema({"sets": {"type": "array", "minItems": 1, "maxItems": 100,
                                                      "items": _schema({"weight_kg": _nonnegative(),
                                                                        "reps": {"type": "integer", "minimum": 1}})}})),
    "calculate_pace": ("training", "根据距离m和耗时秒计算平均配速s/km及速度km/h。", calculate_pace,
                       _schema({"distance_m": _positive(), "duration_seconds": _positive()})),
    "convert_nutrition_label": ("nutrition", "按相同份量单位换算食品标签，不做个人摄入推荐，不将g与ml互转。", convert_nutrition_label,
                                 _schema({"reference_amount": _positive(), "target_amount": _nonnegative(),
                                          "unit": {"type": "string", "enum": ["g", "ml"]},
                                          "nutrients": {"type": "object", "minProperties": 1, "additionalProperties": False,
                                                        "properties": {key: _nonnegative() for key in
                                                                       ("energy_kcal", "energy_kj", "protein_g", "fat_g", "carbohydrate_g", "sodium_mg")}}})),
    "calculate_macro_energy": ("nutrition", "以4/9/4常规系数计算已知蛋白质、脂肪、可利用碳水克数对应能量，不估算个人需求。", calculate_macro_energy,
                               _schema({"protein_g": _nonnegative(), "fat_g": _nonnegative(), "carbohydrate_g": _nonnegative()})),
}


def register_fitness_tools(manager):
    from tooling.tool_manager import Tool
    for name, (_, description, function, schema) in TOOL_DEFINITIONS.items():
        if name in manager._tools:
            continue
        def handler(params, context, function=function):
            try:
                return function(**params)
            except (ValueError, OverflowError, ZeroDivisionError) as error:
                raise CalculationInputError(str(error)) from None
        manager.register(Tool(name=name, description=description, handler=handler, schema=schema))
