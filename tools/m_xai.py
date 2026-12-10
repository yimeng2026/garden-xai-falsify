# -*- coding: utf-8 -*-
"""XAI 忠实性证伪协议（M3）：SHAP/LIME 解释的对抗扰动稳定性检验。

规则：一个"忠实的"解释在以下扰动下应保持相对稳定：
  1) 不影响预测的特征值随机替换（SHAP 归因不应改变）
  2) 移除被 SHAP 标记为最重要的特征 → 预测应显著改变
  3) 移除被标记为最不重要的特征 → 预测应几乎不变

本工具实现判据框架；不依赖特定 XAI 库（SHAP/LIME 均可外接）。
自测用线性模型上的已知 SHAP 值验证。
"""
import json
import math


def shap_stability(original_attrs, perturbed_attrs, threshold=0.8):
    """特征属性余弦相似度 ≥ threshold 则解释稳定。"""
    keys = set(original_attrs) | set(perturbed_attrs)
    dot = sum(original_attrs.get(k, 0) * perturbed_attrs.get(k, 0) for k in keys)
    na = math.sqrt(sum(v ** 2 for v in original_attrs.values()))
    nb = math.sqrt(sum(v ** 2 for v in perturbed_attrs.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def feature_removal_impact(predict_fn, instance, feature_ranking, top_k=3):
    """移除 top-K 特征后预测变化量（应显著）。"""
    base = predict_fn(instance)
    ablated = {k: (0.0 if isinstance(v, float) else "") for k, v in instance.items()
               for k in [list(instance.keys())[i] for i in feature_ranking[:top_k]]}
    ablated_pred = predict_fn(ablated)
    return abs(ablated_pred - base)


def non_feature_perturb(attrs, perturbed_attrs, threshold=0.8):
    """不影响预测的特征扰动不应改变解释。"""
    sim = shap_stability(attrs, perturbed_attrs)
    return sim >= threshold, round(sim, 4)


def selftest():
    # 线性模型：y = 3*x1 + 1*x2，SHAP 应给 x1 更大归因
    attrs = {"x1": 3.0, "x2": 1.0}
    # 非影响特征（x2 的值不变，解释不应大幅改变）
    stable, sim = non_feature_perturb(attrs, {"x1": 3.0, "x2": 1.05}, threshold=0.95)
    assert stable, (stable, sim)
    # 归因符号翻转 → 不稳定
    unstable, sim2 = non_feature_perturb(attrs, {"x1": -3.0, "x2": 1.0}, threshold=0.8)
    assert not unstable, (unstable, sim2)
    print("selftest OK: stable sim=%.4f | flipped sim=%.4f" % (sim, sim2))


if __name__ == "__main__":
    selftest()
