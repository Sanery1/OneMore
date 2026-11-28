"""食品标签及常规营养素能量换算，不估算个人摄入需求。

常规系数依据 FAO Food and Nutrition Paper 77，第3章：
https://www.fao.org/4/y5022e/y5022e04.htm
"""
from .body_metrics import number, result


def convert_nutrition_label(reference_amount, target_amount, unit, nutrients):
    reference = number(reference_amount, "reference_amount")
    target = number(target_amount, "target_amount", positive=False)
    if unit not in {"g", "ml"}:
        raise ValueError("unit 必须为 g 或 ml，不能在缺少密度时互转")
    allowed = {"energy_kcal", "energy_kj", "protein_g", "fat_g", "carbohydrate_g", "sodium_mg"}
    if not isinstance(nutrients, dict) or not nutrients or set(nutrients) - allowed:
        raise ValueError("nutrients 必须提供支持的营养标签字段")
    converted = {key: result(number(value, key, positive=False) * target / reference,
                              key.rsplit("_", 1)[-1], "portion_conversion")["value"]
                 for key, value in nutrients.items()}
    return {"nutrients": converted, "portion": target, "portion_unit": unit,
            "method": "portion_conversion", "is_estimate": False}


def calculate_macro_energy(protein_g, fat_g, carbohydrate_g):
    protein = number(protein_g, "protein_g", positive=False)
    fat = number(fat_g, "fat_g", positive=False)
    carbs = number(carbohydrate_g, "carbohydrate_g", positive=False)
    return result(4 * protein + 9 * fat + 4 * carbs, "kcal", "general_4_9_4", estimate=True,
                  limitations="可利用碳水按4、蛋白质按4、脂肪按9 kcal/g；不涵盖酒精、糖醇等额外来源，不等同所有食品标签精确热量。")
