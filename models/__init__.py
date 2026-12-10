from .base import ActorCritic
from .cnn_policy_net import CNNPolicyNet
from .masking import action_mask, legalize
from .mlp_policy_net import MLPPolicyNet
from .policy_net import N_ACTIONS, N_CHANNELS, VIEW_SIZE, PolicyNet

MODELS = {"PolicyNet": PolicyNet, "MLPPolicyNet": MLPPolicyNet,
          "CNNPolicyNet": CNNPolicyNet}


def build_model(cfg: dict, n_actions: int = N_ACTIONS):
    """Cria o modelo a partir do bloco `model:` da recipe.

    `name` escolhe a classe; os demais campos viram argumentos do construtor.
    """
    kwargs = dict(cfg)
    name = kwargs.pop("name")
    if name not in MODELS:
        raise ValueError(f"modelo desconhecido: {name!r}; use {list(MODELS)}")
    if "channels" in kwargs:
        kwargs["channels"] = tuple(kwargs["channels"])
    return MODELS[name](n_actions=n_actions, **kwargs)


__all__ = ["ActorCritic", "PolicyNet", "MLPPolicyNet", "CNNPolicyNet",
           "MODELS", "build_model", "action_mask", "legalize",
           "N_CHANNELS", "VIEW_SIZE", "N_ACTIONS"]
