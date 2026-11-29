"""轨迹中移除常见凭据字段及密钥文本，避免诊断接口保存认证信息。"""
import re


def redact(value):
    if isinstance(value, dict):
        if isinstance(value.get("tool_name"), str) and value["tool_name"] in {"calculate_bmi", "estimate_body_fat",
                                      "calculate_waist_height_ratio", "calculate_waist_hip_ratio"}:
            value = {**value, "input": "[REDACTED]", "calculation_result": "[REDACTED]"}
        return {key: '[REDACTED]' if re.search(r'password|secret|api.?key|authorization|access.?token|验证码|密码|raw_evidence|sensitive_value', str(key), re.I)
                else redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        text = re.sub(r'\bsk-[A-Za-z0-9_-]{12,}\b', '[REDACTED]', value)
        return re.sub(r'(?i)Bearer\s+[A-Za-z0-9._~+/-]+=*', 'Bearer [REDACTED]', text)
    return value
