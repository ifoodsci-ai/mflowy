from typing import Annotated, Literal

from mflowy.driver.node import node
from mflowy.model.x_y import XySpec
from sklearn.preprocessing import OrdinalEncoder

from ..utils import resolve_cols


@node(namespace="x_transformer")
def ordinal_encoder(
    x_y: XySpec,
    categorical_cols: Annotated[str | list[str] | None, "待编码的分类列，None 自动检测"] = None,
    handle_unknown: Annotated[Literal["error", "use_encoded_value"], "未知类别处理方式"] = "use_encoded_value",
    unknown_value: Annotated[int, "未知类别的编码值"] = -1,
    **_,
):
    """有序编码：将类别映射为整数（0,1,2...），handle_unknown 和 unknown_value 可配，unknown_value 默认 -1。

    X_TRANSFORMER 场景：类别本身有顺序语义（评级/学历/年龄段），或下游为树模型（LGBM/XGBoost 能从整数编码自动学分裂点）。
    无监督需求，不依赖 y。对线性模型慎用——模型会误把整数当连续量。

    label 用于零配置探索阶段（LabelEncoder 封装，固定 unknown→-1）；
    onehot 用于低基数无序类别 + 线性模型的场景；target 用于高基数 + 监督任务的场景（按目标均值编码）；hash 用于极高基数（>1000）+ 内存敏感的场景。
    """
    X = x_y[0]
    categorical_cols = resolve_cols(categorical_cols, X, "category")
    encoder = OrdinalEncoder(
        handle_unknown=handle_unknown,
        # error 模式下 sklearn 要求 unknown_value=None（此前无条件传 -1 → 构造期必崩，
        # 宣传的 handle_unknown="error" 实际不可用——#254 镜像测试钉出）
        unknown_value=unknown_value if handle_unknown == "use_encoded_value" else None,
        encoded_missing_value=unknown_value,
    )
    return ("ordinal", encoder, categorical_cols)
