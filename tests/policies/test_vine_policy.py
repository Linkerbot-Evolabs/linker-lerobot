import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_policy_config
from lerobot.policies.vine.configuration_vine import VineConfig
from lerobot.policies.vine.modeling_vine import VinePolicy, sinusoidal_time_embedding
from lerobot.utils.constants import ACTION, OBS_STATE


def make_config(*, sampler: str = "vine", flow_steps: int = 3) -> VineConfig:
    return VineConfig(
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        device="cpu",
        storage_device="cpu",
        state_encoder_hidden_dim=16,
        latent_dim=16,
        flow_hidden_dims=[32, 32],
        flow_steps=flow_steps,
        flow_sampler=sampler,
        use_torch_compile=False,
    )


def make_batch(batch_size: int = 4) -> dict:
    state = {OBS_STATE: torch.randn(batch_size, 6)}
    next_state = {OBS_STATE: torch.randn(batch_size, 6)}
    return {
        ACTION: torch.randn(batch_size, 3).clamp(-1, 1),
        "reward": torch.randn(batch_size),
        "state": state,
        "next_state": next_state,
        "done": torch.zeros(batch_size),
    }


def test_vine_sampler_is_differentiable_and_clipped():
    policy = VinePolicy(make_config(flow_steps=4))
    batch = make_batch()

    action = policy.actor(batch["state"])
    assert action.shape == (4, 3)
    assert torch.all(action <= 1) and torch.all(action >= -1)

    loss = policy.forward(batch, model="actor")["loss_actor"]
    loss.backward()
    velocity_grads = [p.grad for p in policy.actor.velocity_field.parameters() if p.requires_grad]
    assert velocity_grads
    assert all(grad is not None and torch.isfinite(grad).all() for grad in velocity_grads)

    policy.zero_grad(set_to_none=True)
    critic_loss = policy.forward(batch, model="critic")["loss_critic"]
    critic_loss.backward()
    assert all(p.grad is not None for p in policy.critic_ensemble.parameters())
    # The target actor shares the observation encoder with the critic, but its
    # velocity field is evaluated under no_grad for the Bellman target.
    assert all(p.grad is None for p in policy.actor_target.velocity_field.parameters())


def test_vine_flow_seed_reproduces_actions():
    policy = VinePolicy(make_config(flow_steps=4)).eval()
    observations = {OBS_STATE: torch.randn(2, 6)}

    policy.set_flow_seed(123)
    first = policy.select_action(observations, exploration_noise=0.0)
    policy.set_flow_seed(123)
    second = policy.select_action(observations, exploration_noise=0.0)
    policy.set_flow_seed(124)
    third = policy.select_action(observations, exploration_noise=0.0)

    torch.testing.assert_close(first, second)
    assert not torch.allclose(first, third)


def test_vine_actor_uses_min_q_and_bc(monkeypatch):
    config = make_config(flow_steps=2)
    config.flow_noise_std = 0.0
    config.vine_bc_alpha = 2.5
    policy = VinePolicy(config)
    observations = {OBS_STATE: torch.randn(4, 6)}
    actions = torch.randn(4, 3).clamp(-1, 1)
    with torch.no_grad():
        policy_actions = policy.actor(observations)

    q_values = torch.tensor(
        [[1.0, 3.0, 5.0, 7.0], [2.0, 4.0, 6.0, 8.0]],
        dtype=torch.float32,
    )

    def fake_critic_forward(*args, **kwargs):
        return None, q_values

    monkeypatch.setattr(policy, "critic_forward", fake_critic_forward)
    loss = policy.compute_loss_actor(observations, actions)
    expected = -q_values.min(dim=0).values.mean() + config.vine_bc_alpha * (
        (policy_actions - actions).pow(2).mean(dim=-1).mean()
    )

    torch.testing.assert_close(loss, expected)


def test_euler_and_vine_samplers_have_same_contract():
    vine = VinePolicy(make_config(sampler="vine"))
    euler = VinePolicy(make_config(sampler="euler"))
    observations = {OBS_STATE: torch.randn(2, 6)}

    torch.manual_seed(7)
    vine_action = vine.actor(observations)
    torch.manual_seed(7)
    euler_action = euler.actor(observations)

    assert vine_action.shape == euler_action.shape == (2, 3)
    assert torch.isfinite(vine_action).all()
    assert torch.isfinite(euler_action).all()
    assert not torch.allclose(vine_action, euler_action)


def test_reference_flow_actor_interfaces_are_available():
    policy = VinePolicy(make_config(flow_steps=5))
    actor = policy.actor
    assert actor.num_steps == 5
    assert actor.time_embedding_dim == 64
    assert actor.velocity_net is actor.velocity_field.network
    assert actor.velocity_head is actor.velocity_field.output_layer
    embedding = sinusoidal_time_embedding(torch.tensor([0.0, 0.5, 1.0]), actor.time_embedding_dim)
    assert embedding.shape == (3, actor.time_embedding_dim)
    assert torch.isfinite(embedding).all()


def test_vine_factory_and_checkpoint_roundtrip(tmp_path):
    config = make_config()
    factory_config = make_policy_config(
        "vine", input_features=config.input_features, output_features=config.output_features
    )
    assert factory_config.type == "vine"

    policy = VinePolicy(config)
    save_dir = tmp_path / "vine_policy"
    policy.save_pretrained(save_dir)
    loaded = VinePolicy.from_pretrained(save_dir)
    assert isinstance(loaded.config, VineConfig)
    assert loaded.config.flow_steps == config.flow_steps
    assert loaded.actor.velocity_field.output_layer.out_features == 3
