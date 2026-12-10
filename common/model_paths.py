"""Per-model artifact paths shared by the Figure 1 data-loading pipeline.

Pulled out of the old analyze_style_shift_and_complementarity.py (now removed,
since the rest of that file was exploratory analysis not behind any shipped
result) because figures_src/plot_reward_geometry_edit_profile.py needs this one
dict to locate each model's probe checkpoints and base RM-Bench scores.
"""

MODELS_DIR = {
    "fullhs3": dict(blend_probe="artifacts/probes/fullhs3/alpha_0p07/probes/layer_25.pt", blend_layer=25,
                    standalone_probe="artifacts/probes/fullhs3/alpha_0p1/probes/layer_29.pt", standalone_layer=29,
                    dir_="fullhs3", layer_tag="L25", corr_lam="0.70"),
    "fairx": dict(blend_probe="artifacts/probes/fairx/alpha_0p03/probes/layer_30.pt", blend_layer=30,
                  standalone_probe="artifacts/probes/fairx/alpha_0p1/probes/layer_31.pt", standalone_layer=31,
                  dir_="fairx", layer_tag="L30", corr_lam="1.50"),
    "skywork_llama": dict(blend_probe="artifacts/probes/skywork_llama/alpha_0p1/probes/layer_20.pt", blend_layer=20,
                          standalone_probe="artifacts/probes/skywork_llama/alpha_0p3/probes/layer_30.pt", standalone_layer=30,
                          dir_="skywork_llama", layer_tag="L20", corr_lam="0.10"),
    "skywork_qwen": dict(blend_probe="artifacts/probes/skywork_qwen/alpha_0/probes/layer_35.pt", blend_layer=35,
                         standalone_probe="artifacts/probes/skywork_qwen/alpha_0p1/probes/layer_35.pt", standalone_layer=35,
                         dir_="skywork_qwen", layer_tag="L35", corr_lam="3.00"),
}
