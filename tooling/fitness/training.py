"""训练记录中的负重算术及配速换算，不推荐个人负重。"""
from .body_metrics import number, result


def calculate_training_volume(sets):
    if not isinstance(sets, list) or not 1 <= len(sets) <= 100:
        raise ValueError("sets 必须含 1–100 组")
    volumes = []
    for item in sets:
        if not isinstance(item, dict) or set(item) != {"weight_kg", "reps"}:
            raise ValueError("每组必须明确提供 weight_kg 和 reps")
        weight = number(item["weight_kg"], "weight_kg", positive=False)
        reps = item["reps"]
        if type(reps) is not int or reps <= 0:
            raise ValueError("reps 必须为正整数")
        volumes.append(result(weight * reps, "kg·rep", "external_load_volume")["value"])
    total = sum(number(item["weight_kg"], "weight_kg", positive=False) * item["reps"] for item in sets)
    return result(total, "kg·rep", "external_load_volume", per_set=volumes,
                  limitations="仅统计明确给出的外部负重，不代表不同动作的训练效果或自重有效负荷。")


def calculate_pace(distance_m, duration_seconds):
    distance = number(distance_m, "distance_m")
    duration = number(duration_seconds, "duration_seconds")
    return result(duration / distance * 1000, "s/km", "average_pace",
                  speed_kmh=result(distance / duration * 3.6, "km/h", "average_speed")["value"])
