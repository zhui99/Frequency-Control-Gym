from gymnasium.envs.registration import register

register(
     id="gym_custom/frequency_control-v0",
     entry_point="gym_custom.envs:frequency_control",
     max_episode_steps=300,
)