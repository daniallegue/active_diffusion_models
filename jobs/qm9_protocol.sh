#!/bin/bash
#SBATCH --job-name="QM9 protocol"
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8GB
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=120:00:00
#
# One QM9 protocol for both methods, taken from ActFlow's appendix H.3 so that ABE is compared on ActFlow's terms:
#
#     sbatch jobs/qm9_protocol.sh actflow [seed]
#     sbatch jobs/qm9_protocol.sh abe     [seed]
#
# Shared by construction (the only flags that differ are the method's own):
#   surrogate     ensemble of 5 MLPs (2 x 100 hidden, ReLU, 10% dropout, 90% bootstrap, Adam 1e-3, <= 1000 steps),
#                 std of the members as sigma; features = flow activations at s = 0.9
#   fine-tuning   AdamW, lr $FT_LR, batch 64, 500 gradient steps after every round of 64 queries
#   budget        64 verifier queries per round; ActFlow's 66 warm-up rounds (66 * 64 = 4224 samples, no fine-tuning,
#                 no guidance until 4096 valid ones) are matched by ABE's 4224 verified pretrained draws for D^+_0,
#                 so both spend 1066 * 64 = 68,224 queries in total
#   evaluation    every 10 rounds, 512 draws of the current model, validity-filtered; vendi and coverage_tanimoto
#                 (tau = 0.85) come from the one eval_model both loops share
#   seeds         the same $SEED for both
#
# FT_LR defaults to the paper's 1e-4. Our earlier QM9 runs collapsed at 1e-4 and only dipped at 1e-5, so rerun
# with FT_LR=1e-5 for that variant: FT_LR=1e-5 sbatch jobs/qm9_protocol.sh abe
export PATH="$HOME/.pixi/bin:$PATH"
cd ~/adm
module load eth_proxy 2>/dev/null

METHOD=${1:?usage: qm9_protocol.sh actflow|abe [seed]}
SEED=${2:-0}
FT_LR=${FT_LR:-1e-4}
ROOT=${ROOT:-$SCRATCH/adm/qm9_protocol}
FOLDER="$ROOT/${METHOD}_lr${FT_LR}_seed${SEED}"

COMMON=(
    qm9 ensemble
    --dir "$FOLDER" --seed "$SEED" --resume
    --feat_source flow --feat_timestep 0.9
    --eval_samples 512 --eval_batch_size 256 --eval_every 10
    --ft_lr "$FT_LR" --ft_batch_size 64 --ft_accumulate_steps 1
    --sample_batch_size 64
    --wandb --wandb_project adm-qm9 --wandb_group qm9_protocol --wandb_name "qm9_protocol_${METHOD}_s${SEED}"
    --wandb_tags "$METHOD" protocol
)

case "$METHOD" in
    actflow)
        # beta = 1/10 -> dps_weight 10; 1066 iterations of 64 samples, 500 fine-tuning steps each
        pixi run python -m adm.task_agnostic "${COMMON[@]}" \
            --dps_weight 10 \
            --num_iters 1066 --samples_per_iter 64 \
            --ft_steps 500 --ft_min_dataset_size 4096
        ;;
    abe)
        # 1066 - 66 = 1000 rounds of 64 queries after 4224 initial draws; abe_fit_steps is ABE's ft_steps
        pixi run python -m adm.abe "${COMMON[@]}" \
            --num_iters 1000 \
            --abe_init_samples 4224 --abe_query_budget 64 --abe_pool_size 512 --abe_fit_steps 500 \
            --abe_cost_scale calibrated --abe_reference levy --abe_reference_alpha 1.0 \
            --abe_exclusion_radius 0.2 --abe_smooth_bandwidth 0
        ;;
    *) echo "unknown method $METHOD" >&2; exit 1 ;;
esac
