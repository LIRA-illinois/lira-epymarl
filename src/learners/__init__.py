from .actor_critic_learner import ActorCriticLearner
from .actor_critic_pac_dcg_learner import PACDCGLearner
from .actor_critic_pac_learner import PACActorCriticLearner
from .coma_learner import COMALearner
from .drreinforcer_learner import DrReinforceRLearner
from .lica_learner import LICALearner
from .maddpg_learner import MADDPGLearner
from .maic_learner import MAICLearner
from .ppo_learner import PPOLearner
from .q_learner import QLearner
from .qtran_learner import QLearner as QTranLearner

REGISTRY = {}
REGISTRY["q_learner"] = QLearner
REGISTRY["coma_learner"] = COMALearner
REGISTRY["qtran_learner"] = QTranLearner
REGISTRY["actor_critic_learner"] = ActorCriticLearner
REGISTRY["maddpg_learner"] = MADDPGLearner
REGISTRY["maic_learner"] = MAICLearner
REGISTRY["ppo_learner"] = PPOLearner
REGISTRY["pac_learner"] = PACActorCriticLearner
REGISTRY["pac_dcg_learner"] = PACDCGLearner
# Additional learners
REGISTRY["drreinforcer_learner"] = DrReinforceRLearner
REGISTRY["lica_learner"] = LICALearner


def _build_maic_jax_learner(*args, **kwargs):
    try:
        from .maic_jax_learner import MAICJaxLearner
    except ImportError as error:
        raise ImportError(
            "The JAX MAIC learner requires requirements-jax.txt."
        ) from error
    return MAICJaxLearner(*args, **kwargs)


REGISTRY["maic_jax_learner"] = _build_maic_jax_learner
